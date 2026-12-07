fn main() {
    slint_build::compile("ui/app.slint").unwrap();
    // Windows: embed the app icon in the .exe (Explorer, taskbar, shortcuts)
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/icon.ico");
        res.set("ProductName", "Awaaz");
        res.set("FileDescription", "Awaaz: meri awaaz mein bolo");
        if let Err(e) = res.compile() { println!("cargo:warning=icon not embedded: {e}"); }
    }
}
