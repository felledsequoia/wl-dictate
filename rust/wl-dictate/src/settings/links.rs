//! The author links on the About page: one icon button each. [CMV][CA]

/// `(label shown next to the icon, url)`, in the order of the icon strip
/// (ixud.org logo-mark, X, GitHub; the slint `LinkStrip` draws them so).
pub const LINKS: [(&str, &str); 3] = [
    ("ixud.org", "https://ixud.org/"),
    ("@felledsequoia", "https://x.com/felledsequoia"),
    (
        "github.com/felledsequoia",
        "https://github.com/felledsequoia",
    ),
];

/// The author line under the links.
pub fn author_line() -> String {
    format!("wl-dictate {} by felledsequoia", env!("CARGO_PKG_VERSION"))
}

/// The URL of the `n`-th icon, if there is one.
pub fn url(n: usize) -> Option<&'static str> {
    LINKS.get(n).map(|l| l.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn links_map_to_exact_urls() {
        assert_eq!(url(0), Some("https://ixud.org/"));
        assert_eq!(url(1), Some("https://x.com/felledsequoia"));
        assert_eq!(url(2), Some("https://github.com/felledsequoia"));
        assert_eq!(url(3), None);
    }

    #[test]
    fn author_line_has_version() {
        assert_eq!(
            author_line(),
            format!("wl-dictate {} by felledsequoia", env!("CARGO_PKG_VERSION"))
        );
    }

    #[test]
    fn icons_exist_and_are_svg() {
        for name in ["ixud", "x", "github"] {
            let path = format!("{}/ui/icons/{name}.svg", env!("CARGO_MANIFEST_DIR"));
            let svg = std::fs::read_to_string(&path).expect(&path);
            assert!(svg.contains("<svg"), "{path}");
            assert!(svg.contains("<path") && svg.contains(" d=\""), "{path}");
            assert!(svg.contains("viewBox"), "{path}");
        }
    }
}
