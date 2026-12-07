# Fonts

`NotoNaskhArabic-Regular.ttf` (Noto Naskh Arabic, SIL Open Font License 1.1,
https://fonts.google.com/noto/specimen/Noto+Naskh+Arabic) is bundled so that Urdu text
displays the same on every computer. It has Arabic-script letters only; English text uses
a normal system font (see `signbridge/urdu_text.py`).

To use another Urdu font, drop its `.ttf` here, or set the `SIGNBRIDGE_FONT` environment
variable to the font file path. Fonts that rely on advanced shaping (for example the Nastaliq
style) may not render correctly, because the app joins the letters itself.
