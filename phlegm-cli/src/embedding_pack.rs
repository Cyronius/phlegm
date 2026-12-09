use serde_json::Value;
use std::{
    path::{Path, PathBuf},
    process::Command,
};

pub const FLAGS: &[&str] = &[
    "--embed-packer",
    "--embed-gguf-sha256",
    "--embed-pack-script",
    "--embed-pack-cache",
];

pub struct PreparedPack {
    pub path: PathBuf,
    pub source_sha256: Option<String>,
}

pub type Route = (PathBuf, Option<PathBuf>);

// Shorter-context routes: one short design and any number of `;`-separated mid designs.
pub fn routes<'a>(option: impl Fn(&str) -> Option<&'a str>) -> Result<Vec<Route>, String> {
    let mut routes = Vec::new();
    for tier in ["short", "mid"] {
        let split = |name: String| -> Vec<&'a str> {
            option(&name).map_or_else(Vec::new, |v| v.split(';').collect())
        };
        let designs = split(format!("--embed-{tier}-design"));
        let attentions = split(format!("--embed-{tier}-attention"));
        if (tier == "short" && designs.len() > 1)
            || attentions.len() > designs.len()
            || designs.iter().any(|d| d.trim().is_empty())
        {
            return Err(format!(
                "--embed-{tier}-attention needs one --embed-{tier}-design entry per attention entry"
            ));
        }
        for (i, design) in designs.iter().enumerate() {
            let attention = attentions.get(i).filter(|a| !a.trim().is_empty());
            routes.push((PathBuf::from(design), attention.map(PathBuf::from)));
        }
    }
    Ok(routes)
}

// A fused encoder design takes its own pack; GEMM designs of one family share the full design's pack.
fn is_fused(design: &Path) -> bool {
    design.join("bert_fused/design.json").is_file()
}

// A route's pack, or None for the full design's pack. A fused pack does not depend on the slot count,
// so the fused routes of a model share the first one.
pub fn route_packs<'a>(
    model: &Path,
    full_design: &Path,
    designs: &[&Path],
    option: impl Fn(&str) -> Option<&'a str>,
) -> Result<Vec<Option<PathBuf>>, String> {
    let mut fused = None;
    designs
        .iter()
        .map(|design| {
            if is_fused(design) == is_fused(full_design) {
                return Ok(None);
            }
            if !is_fused(design) {
                return prepare(model, design, &option).map(|pack| Some(pack.path));
            }
            if fused.is_none() {
                fused = Some(prepare(model, design, &option)?.path);
            }
            Ok(fused.clone())
        })
        .collect()
}

pub fn is_gguf(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("gguf"))
}

pub fn prepare<'a>(
    model: &Path,
    design: &Path,
    option: impl Fn(&str) -> Option<&'a str>,
) -> Result<PreparedPack, String> {
    if !is_gguf(model) {
        if FLAGS.iter().any(|name| option(name).is_some()) || option("--embed-python").is_some() {
            return Err("NPUE packing options require a GGUF embedding model".into());
        }
        return Ok(PreparedPack {
            path: model.to_path_buf(),
            source_sha256: None,
        });
    }
    let expected = option("--embed-gguf-sha256")
        .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or("GGUF embedding models require a valid --embed-gguf-sha256")?
        .to_ascii_lowercase();
    let packer = option("--embed-packer").ok_or("GGUF embedding models require --embed-packer")?;
    let script = option("--embed-pack-script")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../open-kernels/utilities/bert-embeddings/pack_gguf.py")
        });
    if !script.is_file() {
        return Err("embedding packing script is missing; provide --embed-pack-script".into());
    }
    let cache = option("--embed-pack-cache")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            model
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join(".npue-cache")
        });
    let python = option("--embed-python")
        .map(std::ffi::OsString::from)
        .or_else(|| std::env::var_os("PHLEGM_EMBED_PYTHON"))
        .unwrap_or_else(|| {
            if cfg!(windows) {
                "python".into()
            } else {
                "python3".into()
            }
        });
    let result = Command::new(python)
        .arg(script)
        .arg(model)
        .arg(design)
        .arg("--packer")
        .arg(packer)
        .arg("--gguf-sha256")
        .arg(&expected)
        .arg("--cache")
        .arg(&cache)
        .output()
        .map_err(|e| format!("starting the embedding packer: {e}"))?;
    if !result.status.success() {
        return Err(format!(
            "embedding packer {}\n{}",
            result.status,
            String::from_utf8_lossy(&result.stderr).trim()
        ));
    }
    let receipt: Value = serde_json::from_slice(&result.stdout)
        .map_err(|e| format!("reading embedding packer receipt: {e}"))?;
    if receipt.get("gguf_sha256").and_then(Value::as_str) != Some(expected.as_str()) {
        return Err("embedding packer did not confirm the requested GGUF hash".into());
    }
    let path = receipt
        .get("pack_path")
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .ok_or("embedding packer omitted the packed model path")?;
    if !path.is_absolute()
        || !path.is_file()
        || !path
            .canonicalize()
            .map_err(|e| e.to_string())?
            .starts_with(cache.canonicalize().map_err(|e| e.to_string())?)
    {
        return Err("embedding packer returned a path outside its cache".into());
    }
    Ok(PreparedPack {
        path,
        source_sha256: Some(expected),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_routes_share_a_pack_and_gemm_routes_use_the_full_one() {
        let root = std::env::temp_dir().join(format!("phlegm-route-packs-{}", std::process::id()));
        for name in ["short/bert_fused", "mid/bert_fused", "long", "full"] {
            std::fs::create_dir_all(root.join(name)).unwrap();
        }
        for name in ["short", "mid"] {
            std::fs::write(root.join(name).join("bert_fused/design.json"), "{}").unwrap();
        }
        let model = root.join("model.npue");
        let (short, mid, long) = (root.join("short"), root.join("mid"), root.join("long"));
        let packs = route_packs(&model, &root.join("full"), &[&short, &mid, &long], |_| None).unwrap();
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(packs, vec![Some(model.clone()), Some(model), None]);
    }
}
