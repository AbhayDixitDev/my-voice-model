package dev.abhaydixit.myvoice;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.Color;
import android.net.Uri;
import android.os.Bundle;
import android.text.InputType;
import android.view.View;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.TextView;

/**
 * My Voice for Android: a thin app around the laptop's myvoice server.
 * The heavy voice model runs on the laptop (GPU); the phone sends text and plays the audio.
 * First launch asks for the laptop address shown in the desktop app ("Use on your phone").
 */
public class MainActivity extends Activity {
    private static final String PREFS = "myvoice";
    private static final String KEY_URL = "server";
    private WebView web;
    private String pendingShare;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().setStatusBarColor(Color.parseColor("#0F9488"));

        web = new WebView(this);
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setMediaPlaybackRequiresUserGesture(false); // play the generated voice right away
        s.setCacheMode(WebSettings.LOAD_DEFAULT);
        web.setWebChromeClient(new WebChromeClient());
        web.setWebViewClient(new WebViewClient() {
            @Override
            public void onReceivedError(WebView v, WebResourceRequest req, WebResourceError err) {
                if (req.isForMainFrame()) showOffline();
            }

            @Override
            public void onPageFinished(WebView v, String url) {
                if (pendingShare != null) { // text shared from another app -> put it in the box
                    String js = "(function(){var t=document.getElementById('text');if(t){t.value="
                            + org.json.JSONObject.quote(pendingShare) + ";t.dispatchEvent(new Event('input'));}})()";
                    v.evaluateJavascript(js, null);
                    pendingShare = null;
                }
            }
        });
        setContentView(web);

        handleShare(getIntent());
        String url = prefs().getString(KEY_URL, null);
        if (url == null) askServer(null); else web.loadUrl(url);
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        handleShare(intent);
        web.reload();
    }

    private void handleShare(Intent i) {
        if (i != null && Intent.ACTION_SEND.equals(i.getAction())) {
            pendingShare = i.getStringExtra(Intent.EXTRA_TEXT);
        }
    }

    private SharedPreferences prefs() { return getSharedPreferences(PREFS, MODE_PRIVATE); }

    /** Ask for the laptop address, e.g. http://192.168.1.20:5050 */
    private void askServer(String error) {
        EditText input = new EditText(this);
        input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        input.setHint("http://192.168.1.20:5050");
        input.setText(prefs().getString(KEY_URL, "http://"));
        input.setSelection(input.getText().length());

        TextView help = new TextView(this);
        help.setText((error != null ? error + "\n\n" : "")
                + "On the laptop, open My Voice (phone access). Copy the link from the \"Use on your phone\" card. "
                + "The phone and the laptop must be on the same Wi-Fi.");
        help.setPadding(0, 0, 0, 24);

        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(56, 24, 56, 0);
        box.addView(help);
        box.addView(input);

        new AlertDialog.Builder(this)
                .setTitle("Connect to your laptop")
                .setView(box)
                .setCancelable(false)
                .setPositiveButton("Connect", (d, w) -> {
                    String u = input.getText().toString().trim();
                    if (!u.startsWith("http")) u = "http://" + u;
                    if (!u.matches(".*:\\d+/?$")) u = u.replaceAll("/$", "") + ":5050";
                    prefs().edit().putString(KEY_URL, u).apply();
                    web.loadUrl(u);
                })
                .show();
    }

    private void showOffline() {
        web.loadData("<html><body style='font-family:sans-serif;background:#f5f7f8;color:#1c2326;padding:32px'>"
                + "<h2>Laptop not reachable</h2><p>Make sure My Voice (phone access) is running on the laptop "
                + "and both devices are on the same Wi-Fi.</p></body></html>", "text/html", "utf-8");
        askServer("Could not reach " + prefs().getString(KEY_URL, "the laptop") + ".");
    }

    @Override
    public void onBackPressed() {
        if (web.canGoBack()) web.goBack(); else super.onBackPressed();
    }

    @Override
    public boolean onKeyDown(int keyCode, android.view.KeyEvent e) {
        if (keyCode == android.view.KeyEvent.KEYCODE_BACK) e.startTracking(); // enables long-press below
        return super.onKeyDown(keyCode, e);
    }

    @Override
    public boolean onKeyLongPress(int keyCode, android.view.KeyEvent e) {
        if (keyCode == android.view.KeyEvent.KEYCODE_BACK) { askServer(null); return true; } // change laptop address
        return super.onKeyLongPress(keyCode, e);
    }
}
