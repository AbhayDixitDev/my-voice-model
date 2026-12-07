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

/// Update: let the system DownloadManager fetch the APK (shows a notification), then open the
/// package installer on it. Falls back to opening the URL in the browser if anything fails.
pub fn download_and_install(url: &str, file: &str, progress: &mut dyn FnMut(u64, u64)) -> anyhow::Result<()> {
    fn run(url: &str, file: &str, progress: &mut dyn FnMut(u64, u64)) -> anyhow::Result<()> {
        let ctx = ndk_context::android_context();
        let vm = unsafe { jni::JavaVM::from_raw(ctx.vm().cast()) }?;
        let mut env = vm.attach_current_thread()?;
        let activity = unsafe { JObject::from_raw(ctx.context().cast()) };

        let svc = env.new_string("download")?;
        let dm = env.call_method(&activity, "getSystemService", "(Ljava/lang/String;)Ljava/lang/Object;", &[JValue::Object(&svc)])?.l()?;
        let jurl = env.new_string(url)?;
        let uri = env.call_static_method("android/net/Uri", "parse", "(Ljava/lang/String;)Landroid/net/Uri;", &[JValue::Object(&jurl)])?.l()?;
        let req = env.new_object("android/app/DownloadManager$Request", "(Landroid/net/Uri;)V", &[JValue::Object(&uri)])?;
        let title = env.new_string("Awaaz update")?;
        env.call_method(&req, "setTitle", "(Ljava/lang/CharSequence;)Landroid/app/DownloadManager$Request;", &[JValue::Object(&title)])?;
        let mime = env.new_string("application/vnd.android.package-archive")?;
        env.call_method(&req, "setMimeType", "(Ljava/lang/String;)Landroid/app/DownloadManager$Request;", &[JValue::Object(&mime)])?;
        // 1 = VISIBILITY_VISIBLE_NOTIFY_COMPLETED
        env.call_method(&req, "setNotificationVisibility", "(I)Landroid/app/DownloadManager$Request;", &[JValue::Int(1)])?;
        // app-specific external folder: no storage permission needed
        let dir = env.new_string("updates")?;
        let name = env.new_string(file)?;
        env.call_method(&req, "setDestinationInExternalFilesDir", "(Landroid/content/Context;Ljava/lang/String;Ljava/lang/String;)Landroid/app/DownloadManager$Request;",
                        &[JValue::Object(&activity), JValue::Object(&dir), JValue::Object(&name)])?;
        let id = env.call_method(&dm, "enqueue", "(Landroid/app/DownloadManager$Request;)J", &[JValue::Object(&req)])?.j()?;

        // poll the download until it finishes
        let col_status = env.new_string("status")?;
        let col_done = env.new_string("bytes_so_far")?;
        let col_total = env.new_string("total_size")?;
        loop {
            std::thread::sleep(std::time::Duration::from_millis(400));
            // a local frame per poll: JNI local refs are capped (512), a long download would overflow
            let row: Option<(i32, i64, i64)> = env.with_local_frame(16, |env| -> jni::errors::Result<_> {
                let q = env.new_object("android/app/DownloadManager$Query", "()V", &[])?;
                let ids = env.new_long_array(1)?;
                env.set_long_array_region(&ids, 0, &[id])?;
                env.call_method(&q, "setFilterById", "([J)Landroid/app/DownloadManager$Query;", &[JValue::Object(&ids)])?;
                let cur = env.call_method(&dm, "query", "(Landroid/app/DownloadManager$Query;)Landroid/database/Cursor;", &[JValue::Object(&q)])?.l()?;
                if !env.call_method(&cur, "moveToFirst", "()Z", &[])?.z()? {
                    env.call_method(&cur, "close", "()V", &[])?;
                    return Ok(None);
                }
                fn col(env: &mut jni::JNIEnv, cur: &JObject, name: &JObject) -> jni::errors::Result<i32> {
                    env.call_method(cur, "getColumnIndex", "(Ljava/lang/String;)I", &[JValue::Object(name)])?.i()
                }
                let (si, di, ti) = (col(env, &cur, &col_status)?, col(env, &cur, &col_done)?, col(env, &cur, &col_total)?);
                let status = env.call_method(&cur, "getInt", "(I)I", &[JValue::Int(si)])?.i()?;
                let done = env.call_method(&cur, "getLong", "(I)J", &[JValue::Int(di)])?.j()?;
                let total = env.call_method(&cur, "getLong", "(I)J", &[JValue::Int(ti)])?.j()?;
                env.call_method(&cur, "close", "()V", &[])?;
                Ok(Some((status, done, total)))
            })?;
            let Some((status, done, total)) = row else { anyhow::bail!("download cancel ho gaya") };
            progress(done.max(0) as u64, total.max(0) as u64);
            match status {
                8 => break,                                         // STATUS_SUCCESSFUL
                16 => anyhow::bail!("download fail ho gaya"),        // STATUS_FAILED
                _ => {}
            }
        }

        // open the installer on the downloaded file
        let file_uri = env.call_method(&dm, "getUriForDownloadedFile", "(J)Landroid/net/Uri;", &[JValue::Long(id)])?.l()?;
        let action = env.new_string("android.intent.action.VIEW")?;
        let intent = env.new_object("android/content/Intent", "(Ljava/lang/String;)V", &[JValue::Object(&action)])?;
        env.call_method(&intent, "setDataAndType", "(Landroid/net/Uri;Ljava/lang/String;)Landroid/content/Intent;", &[JValue::Object(&file_uri), JValue::Object(&mime)])?;
        // FLAG_GRANT_READ_URI_PERMISSION | FLAG_ACTIVITY_NEW_TASK
        env.call_method(&intent, "addFlags", "(I)Landroid/content/Intent;", &[JValue::Int(0x0000_0001 | 0x1000_0000)])?;
        env.call_method(&activity, "startActivity", "(Landroid/content/Intent;)V", &[JValue::Object(&intent)])?;
        Ok(())
    }
    match run(url, file, progress) {
        Ok(()) => Ok(()),
        Err(e) => { open_url(url); Err(anyhow::anyhow!("{e:#} (browser mein download khol diya)")) }
    }
}

/// Open a URL in the browser.
pub fn open_url(url: &str) {
    let _ = (|| -> jni::errors::Result<()> {
        let ctx = ndk_context::android_context();
        let vm = unsafe { jni::JavaVM::from_raw(ctx.vm().cast()) }?;
        let mut env = vm.attach_current_thread()?;
        let activity = unsafe { JObject::from_raw(ctx.context().cast()) };
        let jurl = env.new_string(url)?;
        let uri = env.call_static_method("android/net/Uri", "parse", "(Ljava/lang/String;)Landroid/net/Uri;", &[JValue::Object(&jurl)])?.l()?;
        let action = env.new_string("android.intent.action.VIEW")?;
        let intent = env.new_object("android/content/Intent", "(Ljava/lang/String;Landroid/net/Uri;)V", &[JValue::Object(&action), JValue::Object(&uri)])?;
        env.call_method(&intent, "addFlags", "(I)Landroid/content/Intent;", &[JValue::Int(0x1000_0000)])?;
        env.call_method(&activity, "startActivity", "(Landroid/content/Intent;)V", &[JValue::Object(&intent)])?;
        Ok(())
    })();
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
