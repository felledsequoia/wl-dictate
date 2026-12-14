//! The pinned add-ons (`wldictate/addons.py`): PyPI wheels at the uv.lock
//! versions, the parakeet.cpp release tarball, Hugging Face GGUF files at a
//! fixed revision.

use super::{AddOn, Pin};

const PYPI: &str = "https://files.pythonhosted.org/packages";
const PK_RELEASE: &str = "https://github.com/mudler/parakeet.cpp/releases/download/v0.6.1";
const PK_LIB_DIR: &str = "parakeet-v0.6.1-lib-linux-vulkan-x64";
pub const GGUF_REV: &str = "07a08a3a405d20c5434b9a1442f6e6cf571f57ad";

fn pin(url: String, sha256: &str, size: u64) -> Pin {
    Pin {
        url,
        sha256: sha256.into(),
        size,
    }
}

fn pypi(path: &str, sha256: &str, size: u64) -> Pin {
    pin(format!("{PYPI}/{path}"), sha256, size)
}

/// ONNX Runtime's CUDA provider (~250 MB download).
pub fn cuda() -> AddOn {
    AddOn {
        name: "cuda".into(),
        version: "ort-1.32.0".into(),
        pins: vec![pypi(
            "3f/dd/96aa2326c63667e65282733ce6fa1206389f9f62a62d19187ffb4523b311/\
             onnxruntime_gpu-1.32.0-cp314-cp314-manylinux_2_28_x86_64.whl",
            "98a4ec16dd3c39cff09f1fcbc11fe7cd8074d9953ee6ca3827d5c2847c2a92db",
            251385394,
        )],
        members: vec![(
            "onnxruntime/capi/libonnxruntime_providers_cuda.so".into(),
            "3f243f06b8309433f28d024f6cfb2bb9af5c78a72c8186f73ae137798a513bf4".into(),
        )],
    }
}

/// faster-whisper + CTranslate2 + tokenizers.
pub fn whisper() -> AddOn {
    AddOn {
        name: "whisper".into(),
        version: "fw-1.2.1".into(),
        pins: vec![
            pypi(
                "05/99/49ee85903dee060d9f08297b4a342e5e0bcfca2f027a07b4ee0a38ab13f9/\
                 faster_whisper-1.2.1-py3-none-any.whl",
                "79a66ad50688c0b794dd501dc340a736992a6342f7f95e5811be60b5224a26a7",
                1118909,
            ),
            pypi(
                "ee/d0/9816494d5ff0745bdf9abe5af04e57a103a416444e604cbe83a6eb0aed7b/\
                 ctranslate2-4.8.1-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
                "e3e3aef4670a6c8dcea367401675f82b49b02c18f5837221bcd7cca90b1707a8",
                39494736,
            ),
            pypi(
                "0d/d5/1353e5f677ec27c2494fb6a6725e82d56c985f53e90ec511369e7e4f02c6/\
                 tokenizers-0.23.1-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
                "5075b405006415ea148a992d093699c66eb01952bf59f4d5727089a98bda45a4",
                3346235,
            ),
        ],
        members: vec![],
    }
}

/// parakeet.cpp's Vulkan library.
pub fn vulkan() -> AddOn {
    AddOn {
        name: "vulkan".into(),
        version: "pk-0.6.1".into(),
        pins: vec![pin(
            format!("{PK_RELEASE}/{PK_LIB_DIR}.tar.gz"),
            "52355c4ab9755c1e7326f6e90c365f6ede4597185917abcb307ed1efaa66b9c3",
            18979158,
        )],
        members: vec![(
            format!("{PK_LIB_DIR}/libparakeet.so"),
            "9640f8063f365500e6dedb8fb89e7130ac87615cc16e2f581bb55a9b7b9cc402".into(),
        )],
    }
}

/// Hands-free wake word engine: sherpa-onnx (with its own ONNX Runtime)
/// and sentencepiece.
pub fn handsfree() -> AddOn {
    AddOn {
        name: "handsfree".into(),
        version: "sherpa-2.0.4".into(),
        pins: vec![
            pypi(
                "d1/44/58b27ae47779c51bc4a4b530f8cfa4971dced655ebd5457fb15d9ec00df7/\
                 sherpa_onnx-2.0.4-cp314-cp314-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
                "2995513aec4686ff2f47b50550a08455120543bf7093abdf69c0dc2aa13da901",
                5160487,
            ),
            pypi(
                "eb/49/72fc824414b42d3f0729f9b6ed7f43c1c506b085b0f927f6217ebcbe6c02/\
                 sherpa_onnx_core-2.0.4-py3-none-manylinux2014_x86_64.whl",
                "085a997fd0d12f1b0dcc98c72dfeed8127be31d88399fb28122c524cb4585698",
                11797675,
            ),
            pypi(
                "ad/b3/4269e1c4494b9a17ed6d11a072b3ae52786eac9084bb5c18cdfa9434b5a5/\
                 sentencepiece-0.2.3-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
                "22dce81a65b8a1819eef9fef4970d6581ea0cbde7f58fbbbb42521535eba15e2",
                1716877,
            ),
        ],
        members: vec![],
    }
}

/// (onnx-asr model name, precision) -> (file, sha256, size)
const GGUF_FILES: [(&str, &str, &str, &str, u64); 4] = [
    (
        "nemo-parakeet-tdt-0.6b-v2",
        "f16",
        "tdt-0.6b-v2-f16.gguf",
        "f8df7f5dc7b9ceb5cd0637a81194aab5d93022ace555ce81c8969c7a694b8f3d",
        1404218656,
    ),
    (
        "nemo-parakeet-tdt-0.6b-v2",
        "q8_0",
        "tdt-0.6b-v2-q8_0.gguf",
        "2027e2e1a4dc60ccdd8558f93b15e7c0db4ef8895b4e82e889f3a6275d8119c6",
        903835936,
    ),
    (
        "nemo-parakeet-tdt-0.6b-v3",
        "f16",
        "tdt-0.6b-v3-f16.gguf",
        "8ba47343e1e919895aca90e099150a01ed203ee0942d8ed31e27295efc5abb22",
        1441046400,
    ),
    (
        "nemo-parakeet-tdt-0.6b-v3",
        "q8_0",
        "tdt-0.6b-v3-q8_0.gguf",
        "4d69a4a6683f4f2d952bad794c1357ca6eb628027695b4699c5a9ad4cd07d757",
        940663680,
    ),
];

/// The GGUF add-on for an onnx-asr Parakeet model name and precision.
pub fn gguf_model(model_name: &str, precision: &str) -> Result<AddOn, String> {
    let Some(&(_, _, file, sha, size)) = GGUF_FILES
        .iter()
        .find(|f| f.0 == model_name && f.1 == precision)
    else {
        let mut known: Vec<&str> = GGUF_FILES.iter().map(|f| f.0).collect();
        known.sort_unstable();
        known.dedup();
        return Err(format!(
            "no Vulkan build of '{model_name}' ({precision}); known: {}",
            known.join(", ")
        ));
    };
    let base = format!("https://huggingface.co/mudler/parakeet-cpp-gguf/resolve/{GGUF_REV}");
    Ok(AddOn {
        name: format!("gguf-{}", file.strip_suffix(".gguf").unwrap_or(file)),
        version: GGUF_REV[..12].into(),
        pins: vec![pin(format!("{base}/{file}"), sha, size)],
        members: vec![],
    })
}
