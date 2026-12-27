package it.zonos3tts;

import android.content.Context;
import android.graphics.Typeface;
import android.view.Gravity;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;

import com.google.android.material.card.MaterialCardView;
import com.google.android.material.materialswitch.MaterialSwitch;
import com.google.android.material.radiobutton.MaterialRadioButton;

import java.io.File;

/** Small view helpers (the app UI is built in code, themed by AppTheme / Material3). */
final class Ui {
    private Ui() {}

    /** A Material card containing a vertical column; content goes into the returned
     *  column (a card overlays its direct children instead of stacking them). */
    static LinearLayout card(Context ctx, LinearLayout parent, String title) {
        final MaterialCardView card = new MaterialCardView(ctx);
        final LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.setMargins(0, 20, 0, 20);
        card.setLayoutParams(lp);
        card.setRadius(56f);
        card.setStrokeWidth(0);
        card.setCardElevation(dp(ctx, 2));
        card.setContentPadding(dp(ctx, 24), dp(ctx, 20), dp(ctx, 24), dp(ctx, 24));
        final LinearLayout col = new LinearLayout(ctx);
        col.setOrientation(LinearLayout.VERTICAL);
        card.addView(col);
        final TextView t = new TextView(ctx);
        t.setText(title);
        t.setTextSize(16f);
        t.setTypeface(Typeface.DEFAULT_BOLD);
        t.setTextColor(0xFF0A2E5C);
        col.addView(t);
        col.addView(divider(ctx));
        parent.addView(card);
        return col;
    }

    private static android.view.View divider(Context ctx) {
        final android.view.View v = new android.view.View(ctx);
        v.setBackgroundColor(0x140A2E5C);
        final LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(ctx, 1));
        lp.setMargins(0, dp(ctx, 10), 0, dp(ctx, 10));
        v.setLayoutParams(lp);
        return v;
    }

    static int dp(Context ctx, int v) {
        return (int) (v * ctx.getResources().getDisplayMetrics().density + 0.5f);
    }

    static TextView title(Context ctx, LinearLayout parent, String text, float size, int color) {
        final TextView t = new TextView(ctx);
        t.setText(text);
        t.setTextSize(size);
        t.setTypeface(Typeface.DEFAULT_BOLD);
        if (color != 0) t.setTextColor(color);
        parent.addView(t);
        return t;
    }

    static TextView caption(Context ctx, LinearLayout parent, String text) {
        final TextView t = new TextView(ctx);
        t.setText(text);
        t.setTextSize(13f);
        t.setPadding(0, dp(ctx, 4), 0, dp(ctx, 4));
        parent.addView(t);
        return t;
    }

    /** Small uppercase section header inside a card (e.g. a language name in the voice list). */
    static TextView section(Context ctx, LinearLayout parent, String text) {
        final TextView t = new TextView(ctx);
        t.setText(text);
        t.setTextSize(12f);
        t.setTypeface(Typeface.DEFAULT_BOLD);
        t.setAllCaps(true);
        t.setPadding(0, dp(ctx, 10), 0, dp(ctx, 2));
        parent.addView(t);
        return t;
    }

    static Button button(Context ctx, LinearLayout parent, String text,
                         android.view.View.OnClickListener onClick) {
        final Button b = new Button(ctx);
        b.setText(text);
        b.setOnClickListener(onClick);
        final LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.setMargins(0, dp(ctx, 6), 0, dp(ctx, 6));
        parent.addView(b, lp);
        return b;
    }

    static MaterialSwitch switchRow(Context ctx, LinearLayout parent, String text, boolean checked,
                                    android.widget.CompoundButton.OnCheckedChangeListener on) {
        final MaterialSwitch sw = new MaterialSwitch(ctx);
        sw.setText(text);
        sw.setChecked(checked);
        sw.setPadding(0, dp(ctx, 8), 0, dp(ctx, 8));
        sw.setOnCheckedChangeListener(on);
        parent.addView(sw, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));
        return sw;
    }

    static MaterialRadioButton radioRow(Context ctx, android.widget.RadioGroup group, String text,
                                        boolean checked, int padStartDp) {
        final MaterialRadioButton rb = new MaterialRadioButton(ctx);
        rb.setText(text);
        rb.setTextSize(14f);
        rb.setChecked(checked);
        rb.setPadding(dp(ctx, padStartDp), dp(ctx, 6), 0, dp(ctx, 6));
        group.addView(rb, new android.widget.RadioGroup.LayoutParams(
                android.view.ViewGroup.LayoutParams.MATCH_PARENT,
                android.view.ViewGroup.LayoutParams.WRAP_CONTENT));
        return rb;
    }

    /** The last {@code max} characters of a text file, "" when it cannot be read. */
    static String tail(File f, int max) {
        if (f == null || !f.isFile()) return "";
        try (java.io.RandomAccessFile raf = new java.io.RandomAccessFile(f, "r")) {
            final long len = raf.length();
            final int n = (int) Math.min(len, max);
            raf.seek(len - n);
            final byte[] buf = new byte[n];
            raf.readFully(buf);
            return new String(buf, java.nio.charset.StandardCharsets.UTF_8);
        } catch (Exception e) {
            return "";
        }
    }
}
