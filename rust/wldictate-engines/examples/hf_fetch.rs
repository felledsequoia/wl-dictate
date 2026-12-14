//! `hf_fetch CACHE REPO FILE`: download one file into a Hub-layout cache
//! (used to check `hf::download` on file systems without symlinks).

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let [_, cache, repo, file] = &a[..] else {
        eprintln!("usage: hf_fetch CACHE REPO FILE");
        std::process::exit(2);
    };
    let snap = wldictate_engines::hf::download(
        std::path::Path::new(cache),
        repo,
        wldictate_engines::hf::DEFAULT_REVISION,
        std::slice::from_ref(file),
    );
    match snap {
        Ok(p) => println!("{}", p.display()),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}
