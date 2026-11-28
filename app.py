"""FruitWise Streamlit app (landing page + About Us).  Run with:  streamlit run app.py"""
import streamlit as st

from decision import FRESH, ROTTEN, MIN_IMAGES, MAX_IMAGES, run_workflow
from model_utils import FRUIT_CLASSES, load_image, load_models

st.set_page_config(page_title="FruitWise", page_icon="🍊", layout="wide",
                   initial_sidebar_state="collapsed")

# Dot colours for the "supported fruits" chips (no emoji).
FRUIT_DOT = {"apple": "#f4a6b8", "banana": "#f3dc7a", "grape": "#b9acea",
             "guava": "#b7dcae", "jujube": "#d9a38a", "orange": "#f7b886",
             "pomegranate": "#ee93a6", "strawberry": "#f28b9f"}

# Flat, original fruit illustration used in the banner.
ART = """
<svg viewBox="0 0 400 300" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Fruit illustration">
<circle cx="215" cy="150" r="128" fill="#fff2bd"/>
<circle cx="140" cy="175" r="82" fill="#f7b886"/>
<circle cx="140" cy="175" r="68" fill="#ffd9bd"/>
<g stroke="#fffaf2" stroke-width="5" stroke-linecap="round">
<line x1="140" y1="107" x2="140" y2="243"/><line x1="72" y1="175" x2="208" y2="175"/>
<line x1="92" y1="127" x2="188" y2="223"/><line x1="188" y1="127" x2="92" y2="223"/>
</g>
<circle cx="140" cy="175" r="9" fill="#fffaf2"/>
<circle cx="300" cy="195" r="62" fill="#f4a6b8"/>
<path d="M300 135 C296 118 308 104 326 102 C326 120 316 134 300 135 Z" fill="#a9d3a2"/>
<line x1="300" y1="136" x2="298" y2="120" stroke="#8a6a55" stroke-width="5" stroke-linecap="round"/>
<ellipse cx="282" cy="180" rx="9" ry="16" fill="#fffaf2" opacity=".45" transform="rotate(18 282 180)"/>
<circle cx="318" cy="70" r="22" fill="#b9acea"/><circle cx="318" cy="70" r="5" fill="#8f80cf"/>
<circle cx="356" cy="98" r="17" fill="#c9bfee"/><circle cx="356" cy="98" r="4" fill="#8f80cf"/>
<circle cx="272" cy="86" r="15" fill="#c9bfee"/><circle cx="272" cy="86" r="4" fill="#8f80cf"/>
<path d="M40 70 C60 40 100 40 112 66 C88 84 56 86 40 70 Z" fill="#a9d3a2"/>
<path d="M44 68 C64 60 90 58 108 66" stroke="#fffaf2" stroke-width="3" fill="none" stroke-linecap="round"/>
</svg>
"""

# ---------------------------------------------------------------- styles
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=Fraunces:wght@600;700&display=swap');
:root {
  --cream:#fffaf2; --ink:#3b2a3f; --muted:#7a6a7d;
  --peach:#ffdcc9; --peach-d:#f4b59a;
  --pink:#ffd6e0;  --pink-d:#f0a5b9;
  --mint:#d9eed4;  --mint-d:#a9d3a2;
  --lemon:#fff2bd; --lemon-d:#ecd57a;
  --lav:#e4ddf6;   --lav-d:#b9acea;
}
html, body, [class*="css"], .stMarkdown, button, p, li {font-family: 'DM Sans', sans-serif;}
h1, h2, h3, .serif {font-family: 'Fraunces', Georgia, serif !important;}
header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stSidebar"],
[data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] {display: none !important;}
.stApp {background: var(--cream); color: var(--ink);}
.block-container {max-width: 1080px; padding: 5.5rem 1.2rem 2rem 1.2rem;}

/* ---- navbar ---- */
.nav {position: fixed; top: 0; left: 0; right: 0; z-index: 9999; height: 66px;
  display: flex; align-items: center; justify-content: space-between;
  padding: 0 max(24px, calc((100vw - 1080px) / 2 + 20px));
  background: var(--cream); border-bottom: 1.5px solid #f0e2d0;}
.nav .logo {font-family: 'Fraunces', Georgia, serif; font-weight: 700; font-size: 1.55rem;
  color: var(--ink); display: flex; align-items: center; gap: 10px;}
.nav .logo .dot {width: 22px; height: 22px; border-radius: 50%; background: var(--peach-d);
  position: relative; display: inline-block;}
.nav .logo .dot::after {content: ""; position: absolute; width: 11px; height: 7px; background: var(--mint-d);
  border-radius: 10px 0 10px 0; top: -4px; left: 9px; transform: rotate(-20deg);}
.nav .links a {display: inline-block; margin-left: 6px; padding: 8px 20px; border-radius: 999px;
  text-decoration: none !important; font-weight: 500; color: var(--ink) !important;
  border: 1.5px solid transparent; transition: background .15s;}
.nav .links a:hover {background: var(--lemon);}
.nav .links a.active {background: var(--peach); border-color: var(--peach-d);}

/* ---- hero ---- */
.hero {display: flex; align-items: center; justify-content: space-between; gap: 24px;
  border-radius: 32px; padding: 48px 52px; margin-bottom: 14px; background: var(--peach);
  border: 1.5px solid var(--peach-d); overflow: hidden;}
.hero.lav {background: var(--lav); border-color: var(--lav-d);}
.hero .pill {display: inline-block; background: var(--cream); border: 1.5px solid var(--ink);
  border-radius: 999px; padding: 4px 16px; font-weight: 500; font-size: .85rem; margin-bottom: 18px;}
.hero h1 {margin: 0 0 14px 0; font-size: 3.3rem; font-weight: 700; line-height: 1.08; color: var(--ink);}
.hero p {margin: 0; font-size: 1.08rem; max-width: 520px; color: #5a4660; line-height: 1.6;}
.hero .art {flex: 0 0 340px;} .hero .art svg {width: 100%; height: auto; display: block;}
@media (max-width: 800px) {.hero .art {display: none;} .hero {padding: 34px 28px;} .hero h1 {font-size: 2.4rem;}}

/* ---- section headings ---- */
.sec-title {font-family: 'Fraunces', Georgia, serif; font-size: 1.9rem; font-weight: 700;
  color: var(--ink); margin: 42px 0 4px 0;}
.sec-sub {color: var(--muted); margin: 0 0 18px 0;}

/* ---- equal-size tiles ---- */
.grid4 {display: grid; grid-template-columns: repeat(4, 1fr); gap: 18px; grid-auto-rows: 1fr;}
.grid2 {display: grid; grid-template-columns: repeat(2, 1fr); gap: 18px; grid-auto-rows: 1fr;}
@media (max-width: 900px) {.grid4 {grid-template-columns: repeat(2, 1fr);} .grid2 {grid-template-columns: 1fr;}}
.tile {position: relative; overflow: hidden; border-radius: 26px; padding: 24px 22px; min-height: 220px;
  border: 1.5px solid transparent; box-sizing: border-box;}
.tile::after {content: ""; position: absolute; right: -26px; bottom: -26px; width: 92px; height: 92px;
  border-radius: 50%; background: rgba(255,255,255,.55);}
.tile .label {font-size: .78rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase;
  color: rgba(59,42,63,.6); margin-bottom: 12px;}
.tile h4 {font-family: 'Fraunces', Georgia, serif; margin: 0 0 8px 0; font-size: 1.25rem; font-weight: 700; color: var(--ink);}
.tile p {margin: 0; font-size: .93rem; line-height: 1.55; color: #5a4660; position: relative; z-index: 1;}
.t-peach {background: var(--peach); border-color: var(--peach-d);}
.t-pink  {background: var(--pink);  border-color: var(--pink-d);}
.t-mint  {background: var(--mint);  border-color: var(--mint-d);}
.t-lemon {background: var(--lemon); border-color: var(--lemon-d);}
.t-lav   {background: var(--lav);   border-color: var(--lav-d);}

/* ---- fruit chips ---- */
.chip {display: inline-flex; align-items: center; gap: 9px; background: #fff; border: 1.5px solid #ecdcc8;
  border-radius: 999px; padding: 8px 18px 8px 12px; margin: 4px 6px 4px 0; font-weight: 500; color: var(--ink);}
.chip i {width: 16px; height: 16px; border-radius: 50%; display: inline-block;}

/* ---- upload panel ---- */
[data-testid="stFileUploaderDropzone"] {border: 2px dashed var(--pink-d) !important; background: var(--pink);
  border-radius: 20px;}
[data-testid="stFileUploaderDropzone"] * {color: var(--ink) !important;}
button[kind="primary"] {background: var(--ink) !important; color: var(--cream) !important; border: none !important;
  border-radius: 999px !important; font-weight: 700 !important; padding: .65rem 1rem !important;}
button[kind="primary"]:hover {background: #5a3f61 !important;}

/* ---- result ---- */
.result {border-radius: 28px; padding: 30px; text-align: center; margin: 16px 0; border: 1.5px solid;}
.result.fresh  {background: var(--mint);  border-color: var(--mint-d);  color: #2c5a33;}
.result.rotten {background: var(--pink);  border-color: var(--pink-d);  color: #8a2b45;}
.result.retake {background: var(--lemon); border-color: var(--lemon-d); color: #7a5a10;}
.result .big {font-family: 'Fraunces', Georgia, serif; font-size: 2.6rem; font-weight: 700; margin: 4px 0;}
.result .sub {font-size: 1rem; opacity: .9;}
.badge {display: inline-block; padding: 4px 14px; border-radius: 999px; font-size: .85rem; font-weight: 700; margin: 4px 4px 0 0;}
.badge.fresh {background: var(--mint); color: #2c5a33;} .badge.rotten {background: var(--pink); color: #8a2b45;}
.badge.fruit {background: var(--lav); color: #4a3d85;}
.note {font-size: .85rem; color: var(--muted); margin-top: 10px; text-align: center;}

/* ---- about ---- */
.wide {border-radius: 26px; padding: 28px 30px; background: var(--lemon); border: 1.5px solid var(--lemon-d); margin-bottom: 18px;}
.wide h3 {margin: 0 0 8px 0; font-size: 1.5rem; color: var(--ink);}
.wide p {margin: 0; color: #5a4660; line-height: 1.7;}
.box {min-height: 270px;}
.box h3 {font-family: 'Fraunces', Georgia, serif; margin: 0 0 10px 0; font-size: 1.35rem; color: var(--ink);}
.box ul {margin: 0; padding-left: 18px; position: relative; z-index: 1;}
.box li {color: #5a4660; line-height: 1.6; margin-bottom: 4px; font-size: .95rem;}
.box p {font-size: .95rem; line-height: 1.65;}
.team-av {width: 54px; height: 54px; border-radius: 50%; background: rgba(255,255,255,.7); margin-bottom: 14px;
  display: flex; align-items: center; justify-content: center; font-family: 'Fraunces', Georgia, serif;
  font-weight: 700; font-size: 1.5rem; color: var(--ink);}
.footer {text-align: center; color: var(--muted); font-size: .85rem; margin-top: 44px; padding-bottom: 10px;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def html(s):
    """Render HTML without Markdown turning indented lines into code blocks."""
    st.markdown("\n".join(line.strip() for line in s.strip().splitlines() if line.strip()),
                unsafe_allow_html=True)


def tile(cls, label, title, text):
    return (f'<div class="tile {cls}"><div class="label">{label}</div>'
            f'<h4>{title}</h4><p>{text}</p></div>')


@st.cache_resource
def get_models():
    return load_models()


models = get_models()
page = st.query_params.get("page", "home")
if page not in ("home", "about"):
    page = "home"

# ---------------------------------------------------------------- navbar
html(f"""
<div class="nav">
<div class="logo"><span class="dot"></span>FruitWise</div>
<div class="links">
<a href="?page=home" target="_self" class="{'active' if page == 'home' else ''}">Home</a>
<a href="?page=about" target="_self" class="{'active' if page == 'about' else ''}">About Us</a>
</div>
</div>
""")


# =============================================================== HOME PAGE
def home_page():
    html(f"""
    <div class="hero">
    <div class="hero-text">
    <span class="pill">Deep learning project</span>
    <h1>Is your fruit fresh or rotten?</h1>
    <p>Take two or three photos and FruitWise will name the fruit and check how fresh it looks.
    Read the quick tips below, then try it yourself.</p>
    </div>
    <div class="art">{ART}</div>
    </div>
    """)

    html('<div class="sec-title">How it works</div>'
         '<div class="sec-sub">From photo to answer in four steps.</div>')
    html('<div class="grid4">'
         + tile("t-peach", "Step 01", "Upload photos",
                f"Add {MIN_IMAGES} or {MAX_IMAGES} photos of the same fruit, taken from different sides.")
         + tile("t-lemon", "Step 02", "Fruit is named",
                "The first model identifies the fruit in every photo and checks that they all match.")
         + tile("t-mint", "Step 03", "Freshness is checked",
                "The second model judges each photo as fresh or rotten.")
         + tile("t-lav", "Step 04", "You get a result",
                "If any photo looks rotten, the fruit is marked Rotten. Otherwise it is Fresh.")
         + '</div>')

    html('<div class="sec-title">Before you take your pictures</div>'
         '<div class="sec-sub">Good photos give better results. Read these first.</div>')
    html('<div class="grid4">'
         + tile("t-pink", "Tip 01", "Use good light",
                "Bright, even light works best. Avoid heavy shadows and very dim rooms.")
         + tile("t-mint", "Tip 02", "One fruit per photo",
                "Place a single fruit so that it fills about half of the frame.")
         + tile("t-lemon", "Tip 03", "Show different sides",
                "Take photos of the top, the side and the opposite side. Rot can hide on one side.")
         + tile("t-peach", "Tip 04", "Keep it sharp and clean",
                "Hold the camera steady, use a plain background and keep people out of the shot.")
         + '</div>')

    html('<div class="sec-title">Supported fruits</div>')
    html("".join(f'<span class="chip"><i style="background:{FRUIT_DOT.get(f, "#ddd")}"></i>{f.capitalize()}</span>'
                 for f in FRUIT_CLASSES))

    html('<div class="sec-title">Try it now</div>'
         f'<div class="sec-sub">Upload {MIN_IMAGES}–{MAX_IMAGES} photos of the same fruit (JPG or PNG).</div>')

    if models.is_dummy:
        st.warning("Demo mode: trained models not found in `models/`, so the "
                   "predictions below are placeholders, not real results.")

    files = st.file_uploader("Upload images", type=["jpg", "jpeg", "png"],
                             accept_multiple_files=True, label_visibility="collapsed")
    images = []
    if files:
        if not (MIN_IMAGES <= len(files) <= MAX_IMAGES):
            st.error(f"Please upload {MIN_IMAGES} or {MAX_IMAGES} images "
                     f"(you uploaded {len(files)}).")
        else:
            for f in files:
                try:
                    images.append(load_image(f))
                except Exception:
                    st.error(f"Could not read {f.name}. Please upload a valid image.")
                    images = []
                    break

    if images:
        cols = st.columns(len(images))
        for i, (col, img) in enumerate(zip(cols, images)):
            col.image(img, caption=f"Photo {i + 1}", width="stretch")

        key = tuple((f.name, f.size) for f in files)
        if st.button("Analyse my fruit", type="primary", width="stretch"):
            with st.spinner("Analysing..."):
                st.session_state["result"] = run_workflow(
                    images, models.predict_fruit, models.predict_freshness)
                st.session_state["key"] = key

        result = st.session_state.get("result")
        if result is not None and st.session_state.get("key") == key:
            show_result(result, images)
    else:
        st.info("Upload your photos above to get a result.")

    html('<div class="footer">FruitWise · Deep Learning course project · '
         'Visual assessment only, not a food-safety guarantee.</div>')


def show_result(result, images):
    if result["status"] == "retake":
        html('<div class="result retake"><div class="big">Please retake the photos</div>'
             '<div class="sub">The photos were recognised as different fruit types. '
             'Make sure every photo shows the same fruit.</div></div>')
        st.write("**What the model saw:**")
        for i, (lbl, conf) in enumerate(result["fruit_results"]):
            st.write(f"Photo {i + 1}: **{lbl.capitalize()}** ({conf:.0%})")
    else:
        fruit = result["fruit"]
        cls = "rotten" if result["final"] == ROTTEN else "fresh"
        html(f'<div class="result {cls}"><div class="sub">{fruit.capitalize()}</div>'
             f'<div class="big">{result["final"]}</div>'
             '<div class="sub">Rotten if any photo looks rotten; Fresh only if every photo looks fresh.</div></div>')

        st.write("**Per-photo results**")
        cols = st.columns(len(images))
        for i, col in enumerate(cols):
            fr, fz = result["fruit_results"][i], result["freshness_results"][i]
            fcls = "rotten" if fz[0] == ROTTEN else "fresh"
            with col:
                st.image(images[i], width="stretch")
                html(f'<span class="badge fruit">{fr[0].capitalize()} {fr[1]:.0%}</span><br>'
                     f'<span class="badge {fcls}">{fz[0]} {fz[1]:.0%}</span>')

        if result["final"] == ROTTEN and any(fz[0] == FRESH for fz in result["freshness_results"]):
            st.info("Some photos looked fresh, but one looked rotten. Damage can be on "
                    "one side only, so the fruit is marked Rotten.")

    html('<div class="note">Visual assessment only. Spoilage inside the fruit cannot be seen '
         'from photos, and results depend on lighting and image quality.</div>')


# ============================================================== ABOUT PAGE
def about_page():
    html(f"""
    <div class="hero lav">
    <div class="hero-text">
    <span class="pill">About the project</span>
    <h1>About FruitWise</h1>
    <p>A deep learning project that looks at photos of fruit and tells you
    what it is and whether it still looks fresh.</p>
    </div>
    <div class="art">{ART}</div>
    </div>
    """)

    html("""
    <div class="wide" style="margin-top:22px">
    <h3>What is FruitWise?</h3>
    <p>FruitWise is a computer-vision system that helps people judge fruit quality from
    ordinary phone photos. You upload two or three pictures of one fruit, and the system
    tells you which fruit it is and whether it looks <b>fresh</b> or <b>rotten</b>.
    It was built as a project for our Deep Learning course.</p>
    </div>
    """)

    html("""
    <div class="grid2">
    <div class="tile box t-peach"><h3>How the models work</h3><ul>
    <li><b>Model 1 (fruit type)</b> recognises which of the 8 supported fruits is in each photo.</li>
    <li><b>Model 2 (freshness)</b> decides whether each photo shows a fresh or a rotten fruit.</li>
    <li>Both use <b>MobileNetV2 transfer learning</b>: a network pre-trained on a large image
    collection, then adapted to fruit photos.</li>
    <li>Photos are resized to 224 × 224 pixels first.</li></ul></div>
    <div class="tile box t-mint"><h3>Why use several photos?</h3><ul>
    <li>Spoilage can hide on one side of a fruit, so one photo is not enough.</li>
    <li>All photos must show the <b>same fruit type</b>. If they do not, you are asked to retake them.</li>
    <li>If <b>any</b> photo looks rotten, the final result is <b>Rotten</b>. It is Fresh only
    if every photo looks fresh.</li></ul></div>
    <div class="tile box t-pink"><h3>The data</h3>
    <p>Training uses a public fresh-and-rotten fruit dataset of about 3,200 images covering
    8 fruits (apple, banana, grape, guava, jujube, orange, pomegranate and strawberry),
    split evenly into fresh and rotten. We also test on photos we took ourselves, to see
    how well the models cope with real-world lighting and backgrounds.</p></div>
    <div class="tile box t-lav"><h3>Limitations</h3><ul>
    <li>Only the 8 supported fruits, one fruit per photo.</li>
    <li>Results depend on light and photo quality.</li>
    <li>Rot inside a fruit cannot be seen from the outside.</li>
    <li><b>Not a food-safety tool.</b> It does not guarantee a fruit is safe to eat.</li></ul></div>
    </div>
    """)

    html('<div class="sec-title">Meet the team</div>')
    html('<div class="grid4">'
         '<div class="tile t-peach"><div class="team-av">M</div><h4>Maheen</h4>'
         '<p>Data preparation, training and the models.</p></div>'
         '<div class="tile t-lemon"><div class="team-av">A</div><h4>Amna</h4>'
         '<p>Decision logic, the app and the evaluation.</p></div>'
         '</div>')

    html('<div class="footer">Built with TensorFlow / Keras and Streamlit.</div>')


if page == "about":
    about_page()
else:
    home_page()