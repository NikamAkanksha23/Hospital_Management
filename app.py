import os

import joblib
import pandas as pd
from flask import Flask, Response, jsonify, render_template_string, request

app = Flask(__name__)
BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "randomforest.pkl")
if not os.path.isfile(MODEL_PATH):
    raise SystemExit(f"randomforest.pkl not found. Files next to app.py: {os.listdir(BASE)}")
model = joblib.load(MODEL_PATH)

# Assumed alphabetical label encoding. Check these against your training notebook.
CHOICES = {
    "Gender": ["Female", "Male"],
    "Blood Type": ["A+", "A-", "AB+", "AB-", "B+", "B-", "O+", "O-"],
    "Medical Condition": ["Arthritis", "Asthma", "Cancer", "Diabetes", "Hypertension", "Obesity"],
    "Insurance Provider": ["Aetna", "Blue Cross", "Cigna", "Medicare", "UnitedHealthcare"],
    "Admission Type": ["Elective", "Emergency", "Urgent"],
    "Medication": ["Aspirin", "Ibuprofen", "Lipitor", "Paracetamol", "Penicillin"],
}
RESULTS = {0: "Abnormal", 1: "Inconclusive", 2: "Normal"}
NUMBERS = {"Age": (0, 120, "1"), "Billing Amount": (-5000, 1000000, "0.01")}

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Test result explorer</title>
<style>
:root{--bg:#e8f1f2;--card:#fff;--ink:#12343b;--line:#b9d0d4;--accent:#0b6e75}
@media(prefers-color-scheme:dark){:root{--bg:#0f2226;--card:#173238;--ink:#e6f2f3;--line:#355a61;--accent:#2f9ea6;color-scheme:dark}}
*{box-sizing:border-box}body{margin:0;padding:20px 14px;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
main{max-width:960px;margin:auto;display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}
header,.wide{grid-column:1/-1}h1{margin:0;font:600 2rem Georgia,serif}h2{margin:0 0 12px;font-size:1.1rem}
section{background:var(--card);padding:20px;border-radius:6px;border-top:5px solid var(--accent)}
label{display:block;margin-bottom:10px;font-weight:600}
input,select{width:100%;padding:8px;font:inherit;color:inherit;background:var(--card);border:1px solid var(--line);border-radius:4px}
button{padding:9px 14px;margin:4px 4px 0 0;font:600 .95rem system-ui;background:var(--accent);color:#fff;border:0;border-radius:4px;cursor:pointer}
.bar{display:grid;grid-template-columns:110px minmax(0,1fr) 46px;gap:8px;align-items:center;margin:6px 0}
.bar span:nth-child(2){background:var(--bg);border-radius:6px}.bar i{display:block;height:12px;background:var(--accent);border-radius:6px;transition:width .4s}
#verdict{font:600 1.8rem Georgia,serif}li{cursor:pointer}
</style></head><body><main>
<header><h1>Test result explorer</h1><div>Change any detail and the prediction updates instantly. Learning demo, not medical advice.</div></header>
<section><h2>Patient details</h2><form id="f">
{% for n in features %}<label>{{ n }}
{% if n in choices %}<select name="{{ n }}">{% for c in choices[n] %}<option value="{{ loop.index0 }}">{{ c }}</option>{% endfor %}</select>
{% else %}<input type="number" name="{{ n }}" step="{{ numbers[n][2] }}" min="{{ numbers[n][0] }}" max="{{ numbers[n][1] }}" value="{{ 45 if n == 'Age' else 25000 }}" required>{% endif %}</label>{% endfor %}
<button type="button" id="random">Try a random patient</button><button type="button" id="save">Save to history</button>
</form></section>
<section aria-live="polite"><h2>Prediction</h2><div id="verdict"></div><div id="note"></div><div id="probs"></div>
<h2 style="margin-top:20px">What if the age changed?</h2><div id="ages"></div></section>
<section><h2>What the model relies on most</h2><div id="imp"></div></section>
<section><h2>Saved history</h2><div>Select an entry to load it again.</div><ol id="hist"></ol><button id="clear">Clear history</button></section>
<section class="wide"><h2>Predict many patients at once</h2><p>Upload a CSV with these columns: {{ features|join(", ") }}.</p>
<form action="/batch" method="post" enctype="multipart/form-data"><input type="file" name="file" accept=".csv" required><button>Download predictions</button></form></section>
</main><script>
const f=document.getElementById('f'),$=id=>document.getElementById(id),IMP={{ importance|tojson }};
let last,timer,seq=0;
function bars(el,rows){el.replaceChildren(...rows.map(([name,v])=>{const d=document.createElement('div');d.className='bar';
 const a=document.createElement('span'),t=document.createElement('span'),b=document.createElement('i'),c=document.createElement('span');
 a.textContent=name;b.style.width=v+'%';t.append(b);c.textContent=v+'%';d.append(a,t,c);return d}))}
const values=()=>Object.fromEntries(new FormData(f));
async function predict(){const id=++seq,input=values();last=null;
 try{const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(input)});
 const d=await r.json();if(id!==seq)return;if(!r.ok)throw Error(d.error);
 last={input,result:d.result};$('verdict').textContent=d.result;
 const p=Object.values(d.probabilities).sort((a,b)=>b-a);
 $('note').textContent=p[0]-p[1]<10?'Close call: the model is unsure.':'The model leans clearly towards this result.';
 bars($('probs'),Object.entries(d.probabilities));
 bars($('ages'),d.ages.map(x=>['Age '+x.age+': '+x.result,x.probability]));
 }catch(e){if(id===seq){$('verdict').textContent='No prediction';$('note').textContent=e.message;$('probs').replaceChildren();$('ages').replaceChildren()}}}
f.addEventListener('input',()=>{seq++;last=null;clearTimeout(timer);timer=setTimeout(predict,300)});
f.addEventListener('submit',e=>e.preventDefault());
$('random').onclick=()=>{f.querySelectorAll('select').forEach(s=>s.selectedIndex=Math.random()*s.length|0);
 f.elements['Age'].value=18+(Math.random()*67|0);f.elements['Billing Amount'].value=(Math.random()*50000).toFixed(2);predict()};
let history_=[];try{history_=JSON.parse(localStorage.getItem('h'))||[]}catch(e){}
function show(){try{localStorage.setItem('h',JSON.stringify(history_))}catch(e){}
 $('hist').replaceChildren(...history_.map(h=>{const li=document.createElement('li'),b=document.createElement('button');
 b.textContent='Age '+h.input['Age']+': '+h.result;b.onclick=()=>{for(const [k,v] of Object.entries(h.input))f.elements[k].value=v;predict()};li.append(b);return li}))}
$('save').onclick=()=>{if(last){history_=[last,...history_].slice(0,8);show()}};
$('clear').onclick=()=>{history_=[];show()};
bars($('imp'),IMP);show();predict();
</script></body></html>"""


def score(frame):
    return model.predict_proba(frame[list(model.feature_names_in_)])


@app.route("/")
def home():
    importance = sorted(
        ((n, round(float(v) * 100, 1)) for n, v in zip(model.feature_names_in_, model.feature_importances_)),
        key=lambda x: -x[1],
    )
    return render_template_string(PAGE, features=model.feature_names_in_, choices=CHOICES,
                                  numbers=NUMBERS, importance=importance)


@app.post("/predict")
def predict():
    try:
        data = request.get_json()
        row = {n: float(data[n]) for n in model.feature_names_in_}
        ages = [25, 40, 55, 70]
        frame = pd.DataFrame([row] + [{**row, "Age": a} for a in ages])
        probs = score(frame)
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Fill in every field with a valid number."), 400
    names = [RESULTS[int(c)] for c in model.classes_]
    return jsonify(
        result=names[probs[0].argmax()],
        probabilities={n: round(float(p) * 100, 1) for n, p in zip(names, probs[0])},
        ages=[{"age": a, "result": names[p.argmax()], "probability": round(float(p.max()) * 100, 1)}
              for a, p in zip(ages, probs[1:])],
    )


@app.post("/batch")
def batch():
    try:
        original = pd.read_csv(request.files["file"])
        frame = original[list(model.feature_names_in_)].copy()
        for name, options in CHOICES.items():
            codes = {o.lower(): i for i, o in enumerate(options)}
            frame[name] = frame[name].astype(str).str.strip().str.lower().map(codes)
        if frame.empty or frame.isna().any().any():
            raise ValueError
        probs = score(frame.astype(float))
    except (KeyError, ValueError):
        return "Check the CSV: it needs all columns, no blanks, and category names as shown in the form.", 400
    original["Predicted Result"] = [RESULTS[int(model.classes_[i])] for i in probs.argmax(axis=1)]
    original["Probability %"] = (probs.max(axis=1) * 100).round(1)
    return Response(original.to_csv(index=False), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=predictions.csv"})


app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
