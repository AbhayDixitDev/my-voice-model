//! Android glue: entry point, storage folders, microphone permission (JNI).

use jni::objects::{JObject, JValue};
use slint::android::AndroidApp;
use std::path::PathBuf;

pub fn main(app: AndroidApp) {
    let data = app.internal_data_path().unwrap_or_else(|| PathBuf::from("/data/local/tmp/awaaz"));
    // Saved WAVs go to Download/Awaaz (visible in Files); fall back to app storage if not writable.
    let public = PathBuf::from("/storage/emulated/0/Download/Awaaz");
    let out = if std::fs::create_dir_all(&public).is_ok() && std::fs::write(public.join(".probe"), b"").is_ok() {
        let _ = std::fs::remove_file(public.join(".probe"));
        public
    } else {
        app.external_data_path().unwrap_or_else(|| data.join("saved"))
    };
    if let Err(e) = slint::android::init(app) {
        eprintln!("slint init: {e}");
        return;
    }
    if let Err(e) = crate::run(data, out) {
        eprintln!("awaaz: {e:#}");
    }
}

/// True if RECORD_AUDIO is granted; otherwise asks for it and returns false.
pub fn ensure_record_permission() -> bool {
    fn inner() -> jni::errors::Result<bool> {
        let ctx = ndk_context::android_context();
        let vm = unsafe { jni::JavaVM::from_raw(ctx.vm().cast()) }?;
        let mut env = vm.attach_current_thread()?;
        let activity = unsafe { JObject::from_raw(ctx.context().cast()) };
        let perm = env.new_string("android.permission.RECORD_AUDIO")?;
        let granted = env
            .call_method(&activity, "checkSelfPermission", "(Ljava/lang/String;)I", &[JValue::Object(&perm)])?
            .i()? == 0;
        if granted { return Ok(true); }
        let arr = env.new_object_array(1, "java/lang/String", &perm)?;
        env.call_method(&activity, "requestPermissions", "([Ljava/lang/String;I)V",
                        &[JValue::Object(&arr), JValue::Int(1)])?;
        Ok(false)
    }
    inner().unwrap_or(false)
}
