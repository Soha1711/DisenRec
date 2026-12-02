"""Phase 21: web demonstration.

SCOPE (Issue I): this does NOT accept an MP3 upload -- no audio files exist
in this environment (see docs/methodology/research_assumption_register.md
Issue I) and the training path never used raw audio anyway (Issue C). It
instead lets a user pick a track already in the catalog and shows real
recommendations from the actual trained model -- every result on this page
comes from disenrec.inference.inference_pipeline, nothing is hard-coded.
"""
from pathlib import Path

from flask import Flask, render_template_string, request

from disenrec.inference.inference_pipeline import load_pipeline, recommend_for_track

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ["exp_full", "exp_no_grl", "exp_full_v2", "exp_no_bpr", "exp_no_recon", "exp_no_adv"]

app = Flask(__name__)
_cache = {}


def get_pipeline(exp_name: str):
    if exp_name not in _cache:
        _cache[exp_name] = load_pipeline(ROOT / "experiments" / exp_name)
    return _cache[exp_name]


TEMPLATE = """
<!doctype html>
<title>DisenRec demo</title>
<h1>DisenRec — catalog-based recommendation demo</h1>
<p style="max-width:640px">LIMITATION: no MP3 upload here — no audio files exist in this
environment (see Assumption Register Issue I). Pick a track already in the
4,802-track catalog instead. Every recommendation below comes from the
actual trained model you select, not a hard-coded list.</p>
<form method="get">
  <label>Model:
    <select name="exp">
      {% for e in experiments %}
        <option value="{{e}}" {{'selected' if e==selected_exp else ''}}>{{e}}</option>
      {% endfor %}
    </select>
  </label>
  <label>Track ID:
    <input type="number" name="track_id" value="{{track_id or ''}}">
  </label>
  <button type="submit">Recommend</button>
</form>
{% if results %}
  <h3>Query: track {{track_id}} ({{query_genre}})</h3>
  <table border="1" cellpadding="6">
    <tr><th>Track ID</th><th>Genre</th><th>z_mood cosine similarity</th><th>Most similar features</th></tr>
    {% for r in results %}
      <tr>
        <td>{{r.track_id}}</td>
        <td>{{r.genre}}</td>
        <td>{{"%.4f"|format(r.z_mood_cosine_similarity)}}</td>
        <td>{{ r.explanation.most_similar_features | map(attribute='feature') | join(', ') }}</td>
      </tr>
    {% endfor %}
  </table>
{% elif error %}
  <p style="color:red">{{error}}</p>
{% endif %}
"""


@app.route("/")
def index():
    exp_name = request.args.get("exp", "exp_full")
    track_id_raw = request.args.get("track_id")
    results, query_genre, error, track_id = None, None, None, None
    if track_id_raw:
        try:
            track_id = int(track_id_raw)
            df, recommender = get_pipeline(exp_name)
            if track_id not in set(df.track_id):
                error = f"track_id {track_id} is not in the catalog."
            else:
                results = recommend_for_track(df, recommender, track_id, top_n=10)
                query_genre = df.loc[df.track_id == track_id, "genre_top"].iloc[0]
        except Exception as exc:  # surfaced to the page, not swallowed
            error = f"{type(exc).__name__}: {exc}"
    return render_template_string(TEMPLATE, experiments=EXPERIMENTS, selected_exp=exp_name,
                                   track_id=track_id, results=results, query_genre=query_genre, error=error)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
