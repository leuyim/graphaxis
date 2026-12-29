//! Pure-Rust mathematical embeddings, 1-bit Binary Quantization (POPCNT),
//! Rayon parallel cosine search, and Reciprocal Rank Fusion (RRF).
//!
//! Zero VRAM, zero external neural weights, fully deterministic across CPUs.

use rayon::prelude::*;

pub const MIN_EMBED_DIM: usize = 16;
pub const MAX_EMBED_DIM: usize = 2048;

/// Fold common Latin/Spanish/French/Portuguese/German diacritics into lowercase ASCII.
pub fn fold_ascii_lower(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        let mapped = match ch {
            'A'..='Z' => (ch as u8 + 32) as char,
            'a'..='z' | '0'..='9' | '_' => ch,
            'á' | 'à' | 'â' | 'ä' | 'ã' | 'å' | 'Á' | 'À' | 'Â' | 'Ä' | 'Ã' | 'Å' => 'a',
            'é' | 'è' | 'ê' | 'ë' | 'É' | 'È' | 'Ê' | 'Ë' => 'e',
            'í' | 'ì' | 'î' | 'ï' | 'Í' | 'Ì' | 'Î' | 'Ï' => 'i',
            'ó' | 'ò' | 'ô' | 'ö' | 'õ' | 'Ó' | 'Ò' | 'Ô' | 'Ö' | 'Õ' => 'o',
            'ú' | 'ù' | 'û' | 'ü' | 'Ú' | 'Ù' | 'Û' | 'Ü' => 'u',
            'ñ' | 'Ñ' => 'n',
            'ç' | 'Ç' => 'c',
            'ý' | 'ÿ' | 'Ý' => 'y',
            _ if ch.is_alphanumeric() => ch.to_ascii_lowercase(),
            _ => ' ',
        };
        out.push(mapped);
    }
    out
}

/// Tokenize folded text into contiguous alphanumeric/underscore tokens.
pub fn tokenize_folded(text: &str) -> Vec<String> {
    let folded = fold_ascii_lower(text);
    folded
        .split_whitespace()
        .map(|s| s.trim_matches('_'))
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect()
}

fn is_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "the" | "of" | "a" | "an" | "in" | "on" | "to" | "for" | "with" | "and" | "or"
            | "is" | "at" | "by" | "from" | "as" | "into" | "over" | "under"
            | "de" | "del" | "la" | "el" | "los" | "las" | "un" | "una" | "unos" | "unas"
            | "con" | "para" | "por" | "en" | "y" | "o" | "sobre" | "bajo" | "al" | "su"
    )
}

/// Canonical bilingual EN/ES visual-domain concept graph (~260+ entries).
fn canonical_concept(tok: &str) -> Option<&'static str> {
    let c = match tok {
        // Landscapes & Nature
        "atardecer" | "sunset" | "amanecer" | "sunrise" | "dusk" | "dawn" | "ocaso" => "sunset",
        "sol" | "sun" | "solar" | "soleado" | "sunny" => "sun",
        "luna" | "moon" | "lunar" => "moon",
        "cielo" | "sky" | "cielos" | "skies" | "horizon" | "horizonte" => "sky",
        "montana" | "montanas" | "mountain" | "mountains" | "sierra" | "pico" | "peak" => "mountain",
        "paisaje" | "landscape" | "scenery" | "escenario" | "panorama" => "landscape",
        "agua" | "water" | "oceano" | "ocean" | "mar" | "sea" | "lago" | "lake" | "rio" | "river" => "water",
        "reflejo" | "reflejos" | "reflection" | "reflections" | "mirror" | "espejo" => "reflection",
        "nube" | "nubes" | "cloud" | "clouds" | "nublado" | "cloudy" => "cloud",
        "bosque" | "forest" | "arbol" | "arboles" | "tree" | "trees" => "forest",
        "flor" | "flores" | "flower" | "flowers" | "planta" | "plant" | "hoja" | "leaf" => "flora",
        "desierto" | "desert" | "duna" | "dunes" | "arena" | "sand" => "desert",
        "playa" | "beach" | "costa" | "coast" => "beach",
        "estrella" | "estrellas" | "star" | "stars" | "galaxia" | "galaxy" | "espacio" | "space" => "space",
        "ciberpunk" | "cyberpunk" | "cyber" | "synthwave" | "vaporwave" => "cyber",
        "ciudad" | "city" | "urbano" | "urban" | "skyline" | "edificio" | "building" => "city",
        // Marketing / UI / Typography
        "cartel" | "poster" | "afiche" | "flyer" | "banner" | "portada" | "cover" => "poster",
        "anuncio" | "ad" | "ads" | "marketing" | "marca" | "brand" | "promo" | "campana" | "campaign" => "marketing",
        "lanzamiento" | "launch" | "estreno" | "release" => "launch",
        "tarjeta" | "card" | "cards" | "tarjetas" | "modal" => "card",
        "boton" | "button" | "cta" | "accion" => "cta",
        "titulo" | "title" | "headline" | "tipografia" | "typography" | "texto" | "text" => "text_ui",
        "ui" | "ux" | "interfaz" | "interface" | "app" | "web" | "pantalla" | "screen" => "ui",
        "dashboard" | "tablero" | "grafica" | "chart" | "kpi" | "analytics" | "metricas" => "dashboard",
        "logo" | "logotipo" | "isologo" | "emblema" | "emblem" | "insignia" => "logo",
        "badge" | "etiqueta" | "oferta" | "descuento" | "sale" | "label" | "tag" => "badge",
        "vertical" | "reel" | "story" | "portrait" | "retrato" => "vertical",
        "infografia" | "infographic" | "swiss" | "suizo" | "minimal" | "minimalista" => "editorial",
        // Diagrams & Architecture
        "diagrama" | "diagram" | "esquema" | "schema" | "tecnico" | "technical" => "diagram",
        "arquitectura" | "architecture" | "sistema" | "system" | "infraestructura" => "architecture",
        "pipeline" | "flujo" | "flow" | "flowchart" | "workflow" | "proceso" => "pipeline",
        "nodo" | "nodos" | "node" | "nodes" | "grafo" | "graph" | "redes" | "network" => "graph",
        "base" | "database" | "db" | "qdrant" | "vector" | "vectores" | "embedding" | "embeddings" => "vector_db",
        "api" | "servidor" | "server" | "microservice" | "microservicio" | "cloud_infra" => "backend",
        // Pixel art / Icons / Sprites
        "pixel" | "pixeles" | "pixelart" | "8bit" | "16bit" | "retro" => "pixel",
        "sprite" | "personaje" | "character" | "mascota" | "mascot" | "avatar" => "sprite",
        "robot" | "bot" | "droide" | "android" | "mecha" => "robot",
        "icono" | "icon" | "icons" | "iconos" | "simbolo" | "symbol" | "svg" => "icon",
        "simetrico" | "symmetric" | "simetria" | "symmetry" => "symmetric",
        // 3D PBR / SDF / Geometry / Materials
        "3d" | "raymarch" | "raymarching" | "escena3d" | "volumetric" | "volumetrico" => "3d",
        "sdf" | "sdf3d" | "distance" | "distancia" => "sdf",
        "csg" | "union" | "subtract" | "intersect" | "booleano" | "boolean" => "csg",
        "pbr" | "material" | "materiales" | "shader" | "textura" | "texture" | "brdf" => "pbr",
        "escultura" | "sculpture" | "estatua" | "statue" | "modelo" | "mesh" | "malla" | "glb" | "obj" => "sculpture",
        "vidrio" | "cristal" | "glass" | "crystal" | "refraccion" | "refraction" | "transparente" => "glass",
        "oro" | "dorado" | "gold" | "golden" | "bronce" | "bronze" | "laton" | "brass" => "gold",
        "cromo" | "chrome" | "plata" | "silver" | "acero" | "steel" | "metal" | "metalico" | "metallic" => "metallic",
        "madera" | "wood" | "wooden" | "roble" | "oak" => "wood",
        "piedra" | "stone" | "marmol" | "marble" | "cantera" | "roca" | "rock" | "concreto" => "stone",
        "cuero" | "piel" | "leather" | "sintetico" | "rubber" | "goma" => "leather",
        "esfera" | "sphere" | "orb" | "orbita" | "globo" | "globe" => "orb",
        "toroide" | "torus" | "dona" | "donut" | "anillo" | "ring" | "knot" | "nudo" => "torus",
        "copa" | "goblet" | "vaso" | "cup" | "taza" | "mug" | "botella" | "bottle" => "vessel",
        "cubo" | "cube" | "caja" | "box" | "prisma" | "prism" => "box",
        "cilindro" | "cylinder" | "cono" | "cone" | "capsula" | "capsule" => "cylinder",
        "arco" | "arch" | "arcos" | "arches" | "boveda" | "vault" => "arch",
        // Sports
        "futbol" | "soccer" | "football" | "fifa" | "gol" | "goal" => "soccer",
        "balon" | "ball" | "pelota" | "balls" | "balones" => "ball",
        "cesped" | "pasto" | "grass" | "turf" | "prado" | "lawn" => "grass",
        "cancha" | "field" | "estadio" | "stadium" | "pitch" | "terreno" => "field",
        "pentagono" | "pentagon" | "hexagono" | "hexagon" | "paneles" | "icosaedro" => "soccer_panel",
        "costura" | "costuras" | "stitch" | "seam" | "seams" => "seam",
        // Landmarks
        "eiffel" | "paris" | "francia" | "france" => "eiffel",
        "torre" | "tower" | "rascacielos" | "skyscraper" => "tower",
        "queretaro" | "mexico" | "acueducto" | "aqueduct" => "arcos_qro",
        "monumento" | "monument" | "historico" | "historic" | "landmark" | "patrimonio" => "monument",
        // Colors
        "rojo" | "roja" | "rojos" | "rojas" | "red" | "carmesi" | "crimson" | "escarlata" | "scarlet" | "rubi" => "red",
        "azul" | "azules" | "blue" | "marino" | "navy" | "cobalto" | "cobalt" | "indigo" => "blue",
        "verde" | "verdes" | "green" | "esmeralda" | "emerald" | "lima" | "lime" => "green",
        "amarillo" | "amarilla" | "yellow" | "ambar" | "amber" | "limon" => "yellow",
        "negro" | "negra" | "negros" | "negras" | "black" | "oscuro" | "dark" | "carbon" => "black",
        "blanco" | "blanca" | "blancos" | "blancas" | "white" | "claro" | "light" | "marfil" => "white",
        "morado" | "violeta" | "purpura" | "purple" | "violet" | "magenta" | "lila" => "purple",
        "naranja" | "anaranjado" | "orange" | "coral" | "terracota" | "terracotta" => "orange",
        "rosa" | "rosado" | "pink" | "fucsia" | "fuchsia" => "pink",
        "cian" | "cyan" | "turquesa" | "turquoise" | "teal" | "aqua" => "cyan",
        "gris" | "gray" | "grey" | "ceniza" | "slate" => "gray",
        // Lighting, Optics & Mood
        "estudio" | "studio" | "softbox" | "fotografico" => "studio",
        "dia" | "daylight" | "diurno" | "mediodia" | "outdoor" | "exterior" => "daylight",
        "noche" | "night" | "nocturno" | "medianoche" | "midnight" => "night",
        "neon" | "brillo" | "glow" | "luminoso" | "emissive" | "emisivo" | "laser" => "neon",
        "gi" | "radiance" | "radiosidad" | "global" | "bleed" | "cornell" => "gi",
        "bokeh" | "desenfoque" | "blur" | "profundidad" | "depth" | "dof" => "bokeh",
        "caustica" | "causticas" | "caustic" | "caustics" => "caustics",
        "sombra" | "sombras" | "shadow" | "shadows" | "oclusion" | "ao" => "shadow",
        "cine" | "cinema" | "cinematic" | "cinematografico" | "pelicula" | "film" | "hdr" => "cinema",
        "fotorrealista" | "photoreal" | "photorealistic" | "realista" | "realistic" | "dslr" => "photoreal",
        // Photo editing & Vision
        "foto" | "fotos" | "photo" | "photos" | "imagen" | "image" | "fotografia" | "photograph" => "photo",
        "editar" | "edicion" | "edit" | "editing" | "modificar" | "ajustar" => "edit",
        "recolor" | "recolorear" | "color" | "colores" | "tint" | "tinte" | "cambiar" | "hue" | "oklch" => "recolor",
        "inpaint" | "rellenar" | "borrar" | "quitar" | "remove" | "eliminar" => "inpaint",
        "overlay" | "superponer" | "marca_agua" | "watermark" | "sello" => "overlay",
        "relight" | "iluminar" | "iluminacion" | "lighting" | "exposicion" => "relight",
        "mascara" | "mask" | "segmentar" | "segment" | "segmentacion" | "recortar" | "cutout" => "mask",
        "atom" | "atomo" | "atomos" | "gs2d" | "2dgs" | "gaussiano" | "gaussian" | "splat" => "gs2d",
        _ => return None,
    };
    Some(c)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn fnv1a_64(salt: u64, bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ splitmix64(salt);
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    splitmix64(h)
}

/// 2-hash variance-reduced signed Count-Sketch deposit scaled by 1/sqrt(2).
#[inline]
fn sketch_add(vec: &mut [f32], bucket_dim: usize, salt: u64, feat: &str, weight: f32) {
    const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    let d = bucket_dim.max(1);
    let h1 = fnv1a_64(salt, feat.as_bytes());
    let h2 = splitmix64(h1 ^ 0xd6e8_feb8_6659_fd93);

    let i1 = (h1 as usize) % d;
    let s1 = if (h1 >> 63) == 0 { 1.0f32 } else { -1.0f32 };
    vec[i1] += s1 * weight * INV_SQRT2;

    let i2 = (h2 as usize) % d;
    let s2 = if (h2 >> 63) == 0 { 1.0f32 } else { -1.0f32 };
    vec[i2] += s2 * weight * INV_SQRT2;
}

/// L2-normalize vector in-place; if near-zero, emits deterministic unit basis `[1, 0, ...]`.
#[inline]
pub fn l2_normalize_inplace(vec: &mut [f32]) {
    let mut sum_sq = 0.0f32;
    for &x in vec.iter() {
        sum_sq += x * x;
    }
    let norm = sum_sq.sqrt();
    if norm <= 1e-8 || !norm.is_finite() {
        vec.fill(0.0);
        if !vec.is_empty() {
            vec[0] = 1.0;
        }
        return;
    }
    let inv = 1.0f32 / norm;
    for x in vec.iter_mut() {
        *x *= inv;
    }
}

/// Compute a deterministic, L2-normalized bilingual EN/ES mathematical embedding vector.
///
/// Features:
/// - Unicode diacritic folding (`"balón de fútbol"` == `"balon de futbol"`)
/// - ~260+ bilingual canonical concepts (w=3.2)
/// - Stopword-attenuated unigrams (w=1.25 / 0.25x)
/// - Adjacent word bigrams (w=0.95)
/// - Character 3-grams (w=0.22) and 4-grams (w=0.16)
/// - Matryoshka prefix layout: when `dim > 64`, core concepts/unigrams populate `[0..64]`
///   as well as `[0..dim]` so truncated prefixes retain strong semantic recall.
pub fn embed_text(text: &str, dim: usize) -> Vec<f32> {
    let d = dim.clamp(MIN_EMBED_DIM, MAX_EMBED_DIM);
    let prefix_d = d.min(64);
    let mut vec = vec![0.0f32; d];
    let tokens = tokenize_folded(text);
    if tokens.is_empty() {
        l2_normalize_inplace(&mut vec);
        return vec;
    }

    for (idx, tok) in tokens.iter().enumerate() {
        let sw_scale = if is_stopword(tok) { 0.25f32 } else { 1.0f32 };

        // 1. Canonical bilingual concept channel (strongest cross-lingual anchor)
        if let Some(concept) = canonical_concept(tok) {
            sketch_add(&mut vec, prefix_d, 0x101, concept, 3.2);
            if d > 64 {
                sketch_add(&mut vec, d, 0x201, concept, 2.0);
            }
        }

        // 2. Folded unigram channel
        sketch_add(&mut vec, prefix_d, 0x102, tok, 1.25 * sw_scale);
        if d > 64 {
            sketch_add(&mut vec, d, 0x202, tok, 1.0 * sw_scale);
        }

        // 3. Adjacent word bigram channel (captures phrases like "soccer_ball", "torre_eiffel")
        if idx + 1 < tokens.len() {
            let mut bigram = String::with_capacity(tok.len() + 1 + tokens[idx + 1].len());
            bigram.push_str(tok);
            bigram.push('_');
            bigram.push_str(&tokens[idx + 1]);
            let bi_scale = if is_stopword(tok) && is_stopword(&tokens[idx + 1]) {
                0.2f32
            } else {
                0.95f32
            };
            sketch_add(&mut vec, d, 0x103, &bigram, bi_scale);
        }

        // 4. Character 3-grams and 4-grams for typo/inflection resilience
        if !is_stopword(tok) {
            let chars = tok.as_bytes();
            if chars.len() >= 4 {
                for w in chars.windows(3) {
                    if let Ok(s) = std::str::from_utf8(w) {
                        sketch_add(&mut vec, d, 0x104, s, 0.22);
                    }
                }
            }
            if chars.len() >= 5 {
                for w in chars.windows(4) {
                    if let Ok(s) = std::str::from_utf8(w) {
                        sketch_add(&mut vec, d, 0x105, s, 0.16);
                    }
                }
            }
        }
    }

    l2_normalize_inplace(&mut vec);
    vec
}

/// Embed a batch of texts into a contiguous row-major `N * dim` f32 buffer using Rayon.
pub fn embed_texts_batch(texts: &[String], dim: usize) -> Vec<f32> {
    let d = dim.clamp(MIN_EMBED_DIM, MAX_EMBED_DIM);
    let n = texts.len();
    if n == 0 {
        return Vec::new();
    }
    let mut out = vec![0.0f32; n * d];
    if n >= 32 {
        out.par_chunks_mut(d)
            .zip(texts.par_iter())
            .for_each(|(dst, txt)| {
                let v = embed_text(txt, d);
                dst.copy_from_slice(&v);
            });
    } else {
        for (row, txt) in out.chunks_mut(d).zip(texts.iter()) {
            let v = embed_text(txt, d);
            row.copy_from_slice(&v);
        }
    }
    out
}

/// Pack a row-major `N * dim` f32 matrix into 1-bit sign-quantized `u64` words (32x compression).
pub fn binary_quantize(matrix: &[f32], dim: usize) -> Result<(Vec<u64>, usize), String> {
    if dim == 0 || matrix.len() % dim != 0 {
        return Err("Matrix length must be a non-zero multiple of dim.".to_string());
    }
    let n = matrix.len() / dim;
    let words_per_vec = (dim + 63) / 64;
    let mut packed = vec![0u64; n * words_per_vec];

    let pack_row = |dst: &mut [u64], src: &[f32]| {
        dst.fill(0);
        for (i, &val) in src.iter().enumerate() {
            if val >= 0.0 {
                dst[i / 64] |= 1u64 << (i % 64);
            }
        }
    };

    if n >= 128 {
        packed
            .par_chunks_mut(words_per_vec)
            .zip(matrix.par_chunks(dim))
            .for_each(|(dst, src)| pack_row(dst, src));
    } else {
        for (dst, src) in packed.chunks_mut(words_per_vec).zip(matrix.chunks(dim)) {
            pack_row(dst, src);
        }
    }
    Ok((packed, words_per_vec))
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks_a = a.chunks_exact(4);
    let chunks_b = b.chunks_exact(4);
    let rem_a = chunks_a.remainder();
    let rem_b = chunks_b.remainder();
    for (ca, cb) in chunks_a.zip(chunks_b) {
        s0 += ca[0] * cb[0];
        s1 += ca[1] * cb[1];
        s2 += ca[2] * cb[2];
        s3 += ca[3] * cb[3];
    }
    let mut s = (s0 + s1) + (s2 + s3);
    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        s += x * y;
    }
    s
}

/// 2-stage vector cosine top-K search:
/// - For `N >= 512` and `use_bq_prefilter = true`, uses hardware `POPCNT` Hamming prefilter
///   to pick `max(top_k * prefilter_factor, 64)` candidates, then re-ranks with exact f32 cosine.
/// - Otherwise computes exact f32 cosine across all rows in parallel (Rayon).
pub fn search_cosine_topk(
    query: &[f32],
    matrix: &[f32],
    dim: usize,
    top_k: usize,
    min_score: f32,
    use_bq_prefilter: bool,
    prefilter_factor: usize,
) -> Result<Vec<(usize, f32)>, String> {
    if dim == 0 || query.len() != dim || matrix.len() % dim != 0 {
        return Err("Query/matrix dimensions do not match dim.".to_string());
    }
    let n = matrix.len() / dim;
    if n == 0 || top_k == 0 {
        return Ok(Vec::new());
    }
    let mut q = query.to_vec();
    l2_normalize_inplace(&mut q);

    let mut scored: Vec<(usize, f32)> = if use_bq_prefilter && n >= 512 && top_k * prefilter_factor.max(1) < n {
        let (q_bits, words_per_vec) = binary_quantize(&q, dim)?;
        let (m_bits, _) = binary_quantize(matrix, dim)?;
        let mut hamming: Vec<(usize, u32)> = m_bits
            .par_chunks(words_per_vec)
            .enumerate()
            .map(|(i, row)| {
                let mut dist = 0u32;
                for (&a, &b) in q_bits.iter().zip(row.iter()) {
                    dist += (a ^ b).count_ones();
                }
                (i, dist)
            })
            .collect();
        let cand_k = (top_k.saturating_mul(prefilter_factor.max(4))).max(64).min(n);
        if cand_k < n {
            hamming.select_nth_unstable_by(cand_k, |a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            hamming.truncate(cand_k);
        }
        hamming
            .into_iter()
            .filter_map(|(i, _)| {
                let row = &matrix[i * dim..(i + 1) * dim];
                let mut r_norm_sq = 0.0f32;
                for &x in row {
                    r_norm_sq += x * x;
                }
                if r_norm_sq <= 1e-12 {
                    return None;
                }
                let sc = dot_f32(&q, row) / r_norm_sq.sqrt();
                if sc >= min_score {
                    Some((i, sc))
                } else {
                    None
                }
            })
            .collect()
    } else if n >= 256 {
        matrix
            .par_chunks(dim)
            .enumerate()
            .filter_map(|(i, row)| {
                let mut r_norm_sq = 0.0f32;
                for &x in row {
                    r_norm_sq += x * x;
                }
                if r_norm_sq <= 1e-12 {
                    return None;
                }
                let sc = dot_f32(&q, row) / r_norm_sq.sqrt();
                if sc >= min_score {
                    Some((i, sc))
                } else {
                    None
                }
            })
            .collect()
    } else {
        matrix
            .chunks(dim)
            .enumerate()
            .filter_map(|(i, row)| {
                let mut r_norm_sq = 0.0f32;
                for &x in row {
                    r_norm_sq += x * x;
                }
                if r_norm_sq <= 1e-12 {
                    return None;
                }
                let sc = dot_f32(&q, row) / r_norm_sq.sqrt();
                if sc >= min_score {
                    Some((i, sc))
                } else {
                    None
                }
            })
            .collect()
    };

    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k);
    Ok(scored)
}

/// Reciprocal Rank Fusion over vector and lexical ranked index lists.
pub fn rrf_fuse(
    vec_ranks: &[usize],
    lex_ranks: &[usize],
    w_vec: f32,
    w_lex: f32,
    k: f32,
) -> Vec<(usize, f32)> {
    use std::collections::HashMap;
    let kk = k.max(1.0);
    let mut scores: HashMap<usize, f32> = HashMap::new();
    for (rank, &id) in vec_ranks.iter().enumerate() {
        *scores.entry(id).or_insert(0.0) += w_vec / (kk + (rank as f32) + 1.0);
    }
    for (rank, &id) in lex_ranks.iter().enumerate() {
        *scores.entry(id).or_insert(0.0) += w_lex / (kk + (rank as f32) + 1.0);
    }
    let mut out: Vec<(usize, f32)> = scores.into_iter().collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        dot_f32(a, b)
    }

    #[test]
    fn test_accent_folding_is_exact() {
        let a = embed_text("balón de fútbol 3D", 64);
        let b = embed_text("balon de futbol 3d", 64);
        assert!((cosine(&a, &b) - 1.0).abs() < 1e-5);

        let c = embed_text("Arcos de Querétaro", 128);
        let d = embed_text("arcos de queretaro", 128);
        assert!((cosine(&c, &d) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_bilingual_en_es_alignment_and_unit_norm() {
        let es = embed_text("atardecer sobre montañas con reflejo en agua", 64);
        let en = embed_text("sunset over mountains with water reflection", 64);
        let unrelated = embed_text("receta de pasta italiana", 64);

        let norm_sq: f32 = es.iter().map(|x| x * x).sum();
        assert!((norm_sq - 1.0).abs() < 1e-4);
        let sim_pair = cosine(&es, &en);
        let sim_bad = cosine(&es, &unrelated);
        assert!(sim_pair > 0.55, "expected bilingual sim > 0.55, got {sim_pair}");
        assert!(sim_bad < 0.35, "expected unrelated sim < 0.35, got {sim_bad}");
    }

    #[test]
    fn test_matryoshka_and_bq_popcnt_search_accuracy() {
        let mut texts = Vec::with_capacity(2000);
        for i in 0..2000 {
            if i == 1337 {
                texts.push("classic 3d soccer ball with glossy red panels on green grass".to_string());
            } else {
                texts.push(format!("synthetic chart node {} metric dashboard card ui layout", i % 97));
            }
        }
        let dim = 256;
        let mat = embed_texts_batch(&texts, dim);
        assert_eq!(mat.len(), 2000 * dim);

        let (bits, wpv) = binary_quantize(&mat, dim).unwrap();
        assert_eq!(wpv, 4);
        assert_eq!(bits.len(), 2000 * 4);

        let q = embed_text("balón de fútbol 3d rojo sobre césped", dim);
        let hits = search_cosine_topk(&q, &mat, dim, 5, -1.0, true, 16).unwrap();
        assert!(!hits.is_empty());
        assert_eq!(hits[0].0, 1337, "expected exact target at rank #1, got {:?}", hits);
    }

    #[test]
    fn test_rrf_fuse_orders_consensus_first() {
        let fused = rrf_fuse(&[10, 20, 30], &[20, 40, 10], 1.0, 1.0, 60.0);
        assert_eq!(fused[0].0, 20);
        assert_eq!(fused[1].0, 10);
    }
}
