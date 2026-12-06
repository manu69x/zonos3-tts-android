package it.zonos3tts;

import android.content.Context;
import android.view.Gravity;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;

import com.google.android.material.card.MaterialCardView;

import java.io.File;

/** Small view helpers (the app UI is built in code). */
final class Ui {
    private Ui() {}

    /** A Material card containing a vertical column; content goes into the returned
     *  column (a card overlays its direct children instead of stacking them). */
    static LinearLayout card(Context ctx, LinearLayout parent, String title) {
        final MaterialCardView card = new MaterialCardView(ctx);
        final LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.setMargins(0, 16, 0, 16);
        card.setLayoutParams(lp);
        card.setRadius(40f);
        card.setStrokeWidth(2);
        card.setStrokeColor(0xFFD0D7DE);
        card.setContentPadding(32, 24, 32, 24);
        final LinearLayout col = new LinearLayout(ctx);
        col.setOrientation(LinearLayout.VERTICAL);
        card.addView(col);
        final TextView t = new TextView(ctx);
        t.setText(title);
        t.setTextSize(16f);
        col.addView(t);
        parent.addView(card);
        return col;
    }

    static Button button(Context ctx, LinearLayout parent, String text,
                         android.view.View.OnClickListener onClick) {
        final Button b = new Button(ctx);
        b.setText(text);
        b.setOnClickListener(onClick);
        parent.addView(b, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));
        return b;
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
